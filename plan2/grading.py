"""Deterministic label parsing and evidence-based OPEN aggregation."""
from collections import Counter
import json
import re

def parse_label(fmt, text):
    """답변에서 라벨 하나를 읽는다. 확실하지 않으면 None(보류). 틀리게 읽느니 사람에게 넘긴다."""
    t = re.sub(r"[*_`]+", "", text).strip()          # **B**, `True` 같은 마크다운 강조는 벗긴다
    pats = {"TF": ("true", "false", "True", "False"), "YN": ("yes", "no", "Yes", "No")}
    if fmt in pats:
        a, b, la, lb = pats[fmt]
        lead = re.match(rf"\W*({a}|{b})\b", t, re.I)
        if lead:                                              # 첫 단어가 라벨이면 그것을 답으로 본다
            return la if lead.group(1).lower() == a else lb
        ha, hb = re.search(rf"\b{a}\b", t, re.I), re.search(rf"\b{b}\b", t, re.I)
        return None if bool(ha) == bool(hb) else (la if ha else lb)
    found = set(re.findall(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\)?(?![A-Za-z])", t, re.I))
    m = re.match(r"\s*\(?([A-D])(?:\)|[.:])?(?:\s|$)", t)
    if m and (len(t) <= 3 or re.match(r"\s*(\([A-D]\)|[A-D][).:])", t)):
        found.add(m.group(1))
    return found.pop().upper() if len(found) == 1 else None


STATES = {'present', 'absent', 'contradicted'}


def judge_evidence(raw, unit_id, n_kp, response):
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.IGNORECASE | re.DOTALL)
    text = fence.group(1) if fence else text
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        if not error.msg.startswith('Invalid \\escape'):
            raise
        # Preserve literal LaTeX commands that the judge forgot to JSON-escape.
        repaired = re.sub(r'(?<!\\)((?:\\\\)*)\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})',
                          lambda match: match.group(0) + '\\', text)
        data = json.loads(repaired)
    unit = data['units'][unit_id]
    check = unit['KEYPOINTS']
    points = check['points']
    indices = [point['kp'] for point in points]
    if any(type(index) is not int for index in indices) or sorted(indices) != list(range(1, n_kp + 1)):
        raise ValueError('Key point indices do not match the rubric')
    verified = []
    for point in sorted(points, key=lambda point: point['kp']):
        status, quote = point['s'], point['quote']
        if status not in STATES or not isinstance(quote, str):
            raise ValueError('Invalid judge status or quote')
        if quote not in response:
            literal = quote.translate(str.maketrans({'\r': r'\r', '\n': r'\n', '\t': r'\t',
                                                   '\b': r'\b', '\f': r'\f'}))
            if literal in response:
                quote = literal
        if status != 'absent' and (not quote.strip() or quote not in response or len(quote.split()) > 30):
            status = 'unverified'
        verified.append({'kp': point['kp'], 's': status, 'quote': quote})
    return {
        'points': verified, 'why': check.get('why', ''),
        'additional_content': unit.get('ADDITIONAL_CONTENT'),
    }


def majority(votes, n_kp):
    if len(votes) != 3 or not n_kp:
        raise ValueError('Expected three judge slots and a nonempty rubric')
    decisions = []
    for index in range(n_kp):
        counts = Counter(vote[index]['s'] for vote in votes if vote and vote[index]['s'] in STATES)
        decisions.append(next((status for status, count in counts.items() if count >= 2), None))
    if 'contradicted' in decisions:
        return 'incorrect', 0.0, decisions
    if None in decisions:
        return 'hold', None, decisions
    score = decisions.count('present') / n_kp
    return ('correct' if score == 1 else 'incorrect' if score == 0 else 'partial'), score, decisions

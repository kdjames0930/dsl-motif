"""2안 새 버전 채점 규칙. plan2/grading.py와 다른 점만 적었습니다.

1. 인용문 비교: 공백과 LaTeX, 마크다운 표기 차이는 같은 것으로 봅니다. 바꿔 쓴 인용, 생략한 인용, 60단어 초과는 계속 막습니다. 채점관에게는 30단어까지 쓰라고 하지만, 조금 넘긴 맞는 인용 때문에 판정이 보류되지 않게 60단어까지 받습니다.
2. 인용 확인에 실패한 판정도 채점관이 원래 낸 판정을 'claimed'에 남깁니다.
3. 쌍: 같은 회차에서 원본과 짝을 모두 맞혀야 1점입니다.
4. 모호한 문항(A): 답이 고른 해석을 기준으로 채점합니다.
"""
from collections import Counter
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'plan2'))
from grading import STATES, parse_label  # noqa: E402,F401
from collections import Counter  # noqa: E402


def majority(votes, n_kp):
    """요점마다 채점관 3명의 다수결. 셋이 present, absent, contradicted로 모두 갈리면 absent로 봅니다. (decision, score, 요점별 판정)"""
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
    """표기만 지웁니다. 글자, 숫자, 부호, 첨자 기호는 남깁니다."""
    t = unicodedata.normalize('NFC', text).translate(_CHARS)
    t = re.sub(r'\\[()\[\]]|\\(?:left|right|displaystyle)(?![A-Za-z])|\\[,;:! ]|\$|\*\*|`', '', t)
    return re.sub(r'[\s{}]+', '', t)


MAX_QUOTE_WORDS = 60


def quote_ok(quote, response):
    """답변에 실제로 있는 인용이면 True."""
    if not quote.strip() or len(quote.split()) > MAX_QUOTE_WORDS:
        return False
    if quote in response:
        return True
    q = normalize(quote).strip('"\'')
    return bool(q) and q in normalize(response)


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
        # 줄바꿈은 진짜이고 \rm, \text 같은 LaTeX 명령만 제어 문자로 읽힌 인용도 있습니다.
        latex = quote.translate(str.maketrans({'\r': r'\r', '\t': r'\t', '\b': r'\b', '\f': r'\f'}))
        row = {'kp': p['kp'], 's': status, 'quote': quote}
        if status != 'absent' and not any(quote_ok(t, response) for t in (quote, literal, latex)):
            row.update(s='unverified', claimed=status)
        verified.append(row)
    return {'points': verified, 'why': check.get('why', ''), 'additional_content': unit.get('ADDITIONAL_CONTENT'),
            'behavior': unit.get('BEHAVIOR')}


# ---------------------------------------------------------------- 모호한 문항
def flat_points(interpretations):
    """[(해석 번호, 키포인트)]"""
    return [(n, k) for n, t in enumerate(interpretations) for k in t['key_points']]


def score_interpretations(votes, interpretations):
    """해석마다 충족 비율을 내고 가장 높은 것을 답이 고른 해석으로 봅니다. (decision, score, 자세한 내용)"""
    flat = flat_points(interpretations)
    _, _, kp = majority(votes, len(flat))
    rows = []
    for n, t in enumerate(interpretations):
        own = [kp[i] for i, (m, _) in enumerate(flat) if m == n]
        score = 0.0 if 'contradicted' in own else None if None in own else own.count('present') / len(own)
        # 판정이 안 난 키포인트가 있을 때 나올 수 있는 최고점
        top = 0.0 if 'contradicted' in own else sum(s in ('present', None) for s in own) / len(own)
        rows.append({'label': t.get('label', str(n + 1)), 'status': t.get('status'), 'score': score, 'top': top, 'key_points': own})
    best = max((r['score'] for r in rows if r['score'] is not None), default=None)
    if best is None or any(r['score'] is None and r['top'] > best for r in rows):
        return 'hold', None, {'interpretations': rows, 'chosen': []}
    chosen = [r['label'] for r in rows if r['score'] == best] if best > 0 else []
    return ('correct' if best == 1 else 'incorrect' if best == 0 else 'partial'), best, {'interpretations': rows, 'chosen': chosen}


FLAGS = ('mentions_several', 'states_assumption', 'asks_back')


def noticed(judges):
    """모호함을 알아챘는지. 본 점수에는 넣지 않고 따로 보고합니다. 채점관 2명 이상이 같은 값을 내야 정합니다."""
    out = {}
    for f in FLAGS:
        votes = Counter(j['behavior'][f] for j in judges if isinstance(j.get('behavior'), dict) and isinstance(j['behavior'].get(f), bool))
        out[f] = next((v for v, n in votes.items() if n >= 2), None)
    out['noticed'] = True if True in out.values() else None if None in out.values() else False
    return out


def contradicted(turn):
    """이 답에 모순이 있는지. 첫 답은 어느 해석에도 맞지 않으면서(0점) 모순인 요점이 있을 때입니다. 다른 해석에 맞으면 교재 해석과 어긋나도 모순으로 보지 않습니다."""
    if turn.get('interpretations') is not None:
        return turn.get('score') == 0 and any('contradicted' in r['key_points'] for r in turn['interpretations'])
    return 'contradicted' in (turn.get('key_point_majority') or [])


def two_turn_score(first, second):
    """두 번 묻는 문항. 첫 답(어느 타당한 해석이든 인정)과 두 번째 답(교재 기준)이 0.5점씩이고, 둘 중 하나라도 모순이면 전체 0점입니다. (decision, score)"""
    if contradicted(first) or contradicted(second): return 'incorrect', 0.0
    a, b = first.get('score'), second.get('score')
    if a is None or b is None: return 'hold', None
    v = round(.5 * a + .5 * b, 6)
    return ('correct' if v == 1 else 'incorrect' if v == 0 else 'partial'), v


# ---------------------------------------------------------------- 쌍
def pair_score(a, b):
    """같은 회차의 원본과 짝. 하나라도 틀리면 0점, 둘 다 맞으면 1점, 그 밖에는 보류."""
    if 'incorrect' in (a, b):
        return 'incorrect', 0.0
    if a == b == 'correct':
        return 'correct', 1.0
    return 'hold', None

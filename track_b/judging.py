"""Track B: bullet parsing, judge-output parsing, majorities, routing, and per-card metrics. Stdlib only (Python 3.9+).

Schema confirmed 2026-12-10.
"""
from collections import Counter
import json
import re

SCOPES = ('S1', 'S2', 'S3')
SUBAREAS = ('components', 'mechanism', 'conditions', 'relations')
ATOM_STATES = {'present', 'partial', 'absent', 'contradicted'}
SOURCE_STATES = {'supported', 'contradicted', 'not_in_source'}
OWN_STATES = {'correct', 'incorrect', 'cannot_judge'}
VALUE = {'present': 1.0, 'partial': 0.5, 'absent': 0.0, 'contradicted': 0.0}
THRESHOLDS = {'know_coverage': 0.7, 'know_depth': 2, 'unknown_coverage': 0.3, 'min_accuracy_facts': 5,
              'version': 'provisional-v1'}  # to be calibrated against Track A
HOLD = 'hold'
# Track B score (0 to 100): weighted mean of four parts, each on a 0 to 1 scale. Coverage carries the most weight because
# it is the atom-level measure that matches Track A. Accuracy comes second, so that wrong claims cost a model clearly.
# Depth is mostly implied by coverage (card-level r = 0.84 in our runs) and breadth looks at the first answer only, so
# both add a small bonus. Changed on 2026-12-31 from 0.50, 0.20, 0.15, 0.15.
SCORE_WEIGHTS = {'coverage': 0.50, 'depth': 0.10, 'breadth': 0.10, 'accuracy': 0.30}

BULLET = re.compile(r'^\s*(?:[-*•‣▪◦–]|\d{1,3}[.)])\s+(.*\S)\s*$')


# ---------------------------------------------------------------- bullets

def clean(text):
    return text.replace('**', '').strip()


def parse_bullets(raw):
    """Bullet texts of one answer. Indented sub-bullets are separate bullets; a non-bullet line right after a
    bullet continues it; other non-bullet lines (preamble, headings) are dropped. No bullets at all -> one
    entry per non-empty line. Returns (bullets, n_dropped_lines)."""
    lines = [l for l in (raw or '').splitlines()]
    bullets, dropped, prev_bullet = [], 0, False
    if not any(BULLET.match(l) for l in lines):
        out = [clean(l) for l in lines if l.strip() and not re.fullmatch(r'\s*#+.*|\s*[-=*_]{3,}\s*', l)]
        return [b for b in out if b], 0
    for line in lines:
        m = BULLET.match(line)
        if m:
            text = clean(m.group(1))
            if text:
                bullets.append(text)
                prev_bullet = True
            continue
        if not line.strip():
            prev_bullet = False
            continue
        if prev_bullet and line[:1].isspace():
            bullets[-1] += ' ' + clean(line)
        else:
            dropped += 1
            prev_bullet = False
    return bullets, dropped


def bullet_records(turn_texts):
    """[{id, turn, k, text, word_count}] over all turns, in turn order."""
    out = []
    for t, texts in enumerate(turn_texts):
        for k, text in enumerate(texts, 1):
            out.append({'id': f't{t}-b{k}', 'turn': t, 'k': k, 'text': text, 'word_count': len(text.split())})
    return out


def show_bullets(bullets):
    return '\n'.join(f"[{b['id']}] {b['text']}" for b in bullets) or '(empty answer)'


# ---------------------------------------------------------------- judge output

def load_unit(raw, unit_id):
    """Parse a judge's one-line JSON (fenced or not) and return its unit. Same LaTeX repair as track_a/scoring.py."""
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.IGNORECASE | re.DOTALL)
    text = fence.group(1) if fence else text
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        if not error.msg.startswith('Invalid \\escape'):
            raise
        data = json.loads(re.sub(r'(?<!\\)((?:\\\\)*)\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})',
                                 lambda m: m.group(0) + '\\', text))
    return data['units'][unit_id]


def find_quote(quote, bullets):
    """Return the id of a bullet that contains the quote verbatim (no length limit), else None."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    candidates = [quote, quote.translate(str.maketrans(
        {'\r': r'\r', '\n': r'\n', '\t': r'\t', '\b': r'\b', '\f': r'\f'}))]
    for q in candidates:
        for b in bullets:
            if q in b['text']:
                return b['id']
    return None


def _indexed(items, key, n):
    if not isinstance(items, list) or sorted(x.get(key) for x in items) != list(range(1, n + 1)):
        raise ValueError(f'{key} indices do not match 1..{n}')
    return sorted(items, key=lambda x: x[key])


def atom_votes(raw, unit_id, n_atoms, bullets):
    """One judge's atom labels. A non-absent label needs ≥1 quote and every quote verbatim in one bullet;
    otherwise 'unverified' (counted as an absent vote)."""
    out = []
    for point in _indexed(load_unit(raw, unit_id)['atoms'], 'a', n_atoms):
        status = point['s']
        if status not in ATOM_STATES:
            raise ValueError(f'bad atom status {status!r}')
        quotes = point.get('quotes')
        if quotes is None:
            quotes = [point['quote']] if point.get('quote') else []
        if not isinstance(quotes, list):
            raise ValueError('quotes must be a list')
        quotes = [q for q in quotes if isinstance(q, str) and q.strip()]
        found = [find_quote(q, bullets) for q in quotes]
        if status != 'absent' and (not quotes or None in found):
            status = 'unverified'
        out.append({'s': status, 'quotes': quotes, 'bullets': [f for f in found if f]})
    return out


def label_votes(raw, unit_id, bullet_ids, n_atoms):
    """One judge's labels for every unique bullet, keyed by bullet id."""
    items = load_unit(raw, unit_id)['bullets']
    if not isinstance(items, list) or sorted(str(x.get('b')) for x in items) != sorted(bullet_ids):
        raise ValueError('bullet ids do not match')
    out = {}
    for x in items:
        atom = x.get('atom')
        if not (atom is None or (type(atom) is int and 1 <= atom <= n_atoms)):
            raise ValueError(f'bad atom number {atom!r}')
        if x.get('subarea') not in SUBAREAS + ('other',) or x.get('scope') not in SCOPES \
                or not isinstance(x.get('fact'), bool):
            raise ValueError('bad bullet label')
        out[x['b']] = {'fact': x['fact'], 'atom': atom, 'subarea': x['subarea'], 'scope': x['scope']}
    return out


def dedup_votes(raw, unit_id, n_pairs):
    return [bool(p['same']) for p in _indexed(load_unit(raw, unit_id)['pairs'], 'p', n_pairs)]


def extra_votes(raw, unit_id, n_claims, source_ids):
    """One judge's labels per claim; a source verdict without a valid evidence id becomes 'unverified'."""
    out = []
    for c in _indexed(load_unit(raw, unit_id)['claims'], 'c', n_claims):
        src, own, off = c['source'], c['own'], c.get('off_topic')
        if src not in SOURCE_STATES or own not in OWN_STATES or not isinstance(off, bool):
            raise ValueError('bad extra-claim label')
        evidence = [e for e in c.get('evidence') or [] if e in source_ids]
        if src != 'not_in_source' and not evidence:
            src = 'unverified'
        out.append({'source': src, 'own': own, 'off_topic': off, 'evidence': evidence})
    return out


# ---------------------------------------------------------------- majorities

def majority(labels, valid=None):
    counts = Counter(x for x in labels if valid is None or x in valid)
    return next((label for label, n in counts.most_common() if n >= 2), None)


def atom_decisions(judge_votes, n_atoms):
    """Per-atom majority over the judges that returned votes; unverified counts as absent; no majority -> hold."""
    out = []
    for i in range(n_atoms):
        labels = ['absent' if v[i]['s'] == 'unverified' else v[i]['s'] for v in judge_votes if v]
        out.append(majority(labels, ATOM_STATES) or HOLD)
    return out


def bullet_labels(judge_labels, bullet_id):
    """Majority per field for one bullet; no majority -> 'hold'. atom keeps None (unlinked) as a value."""
    votes = [v[bullet_id] for v in judge_labels if v]
    out = {}
    for field in ('fact', 'atom', 'subarea', 'scope'):
        keyed = [json.dumps(v[field]) for v in votes]
        m = majority(keyed)
        out[field] = json.loads(m) if m is not None else HOLD
    return out


def extra_decisions(judge_votes, n_claims):
    """Per claim: (stage1, final, off_topic). stage1/final in correct|wrong|unjudged; off_topic bool (no majority
    -> False)."""
    out = []
    for i in range(n_claims):
        votes = [v[i] for v in judge_votes if v]
        s = majority([v['source'] for v in votes], SOURCE_STATES)
        s1 = {'supported': 'correct', 'contradicted': 'wrong'}.get(s, 'unjudged')
        if s1 != 'unjudged':
            final = s1
        else:
            o = majority([v['own'] for v in votes], OWN_STATES)
            final = {'correct': 'correct', 'incorrect': 'wrong'}.get(o, 'unjudged')
        out.append((s1, final, majority([v['off_topic'] for v in votes]) is True))
    return out


# ---------------------------------------------------------------- routing

def routed_to_extra(bullet, atom_decision):
    """Schema §5: unique fact bullets that are unlinked (null or hold), or linked to an atom decided absent/hold."""
    if bullet.get('dup_of') or bullet['labels']['fact'] is False:
        return False
    atom = bullet['labels']['atom']
    if atom is None or atom == HOLD:
        return True
    return atom_decision[atom - 1] in ('absent', HOLD)


# ---------------------------------------------------------------- metrics

def _sum_by_scope(scopes, values):
    total, n, hold = Counter(), Counter(), Counter()
    for s, v in zip(scopes, values):
        if v is None:
            hold[s] += 1
        else:
            total[s] += v
            n[s] += 1
    return total, n, hold


def _coverage(total, n):
    scored = [s for s in SCOPES if n[s]]
    return round(sum(total[s] / n[s] for s in scored) / len(scored), 3) if scored else None


def depth_level(total, n):
    level = 0
    for s in SCOPES:
        if n[s] and total[s] * 2 >= n[s]:
            level += 1
        else:
            break
    return level


def view_metrics(atoms, decisions, bullets, extras, reviews=None):
    """Metrics for one view.

    atoms: [{atom_id, scope}]; decisions: per atom present|partial|absent|contradicted|hold;
    bullets: this view's bullet records (with labels, dup_of); extras: {bullet_id: (stage1, final, off_topic)} for
    this view's routed bullets; reviews: {atom_id: confirmed|overturned} for contradicted atoms.
    """
    reviews = reviews or {}
    scopes = [a['scope'] for a in atoms]
    value = [None if d == HOLD else VALUE[d] for d in decisions]
    strict = [None if d == HOLD else float(d == 'present') for d in decisions]
    lenient = [None if d == HOLD else float(d in ('present', 'partial')) for d in decisions]
    total, n, hold = _sum_by_scope(scopes, value)
    contra = [a for a, d in zip(atoms, decisions) if d == 'contradicted']
    review = {a['atom_id']: reviews.get(a['atom_id'], 'pending') for a in contra}
    confirmed = [a for a in contra if review[a['atom_id']] == 'confirmed']
    n_present = sum(d == 'present' for d in decisions)

    live = {b['id']: b for b in bullets if not b.get('dup_of')}
    on_topic = {k: v for k, v in extras.items() if not v[2]}

    def accuracy(index):
        right = n_present + sum(v[index] == 'correct' for v in on_topic.values())
        wrong = len(confirmed) + sum(v[index] == 'wrong' for v in on_topic.values())
        if right + wrong < THRESHOLDS['min_accuracy_facts']:
            return None
        return round(right / (right + wrong), 3)

    valid = {s: set() for s in SUBAREAS}
    for b in live.values():
        lab = b['labels']
        if lab['fact'] is False or lab['subarea'] not in valid:
            continue
        if b['id'] in on_topic and on_topic[b['id']][1] == 'correct':
            valid[lab['subarea']].add(('extra', b['id']))
        elif isinstance(lab['atom'], int) and decisions[lab['atom'] - 1] == 'present':
            valid[lab['subarea']].add(('atom', lab['atom']))

    wrong_extra = Counter(live[k]['labels']['scope'] for k, v in on_topic.items() if v[1] == 'wrong')
    contra_by_scope = Counter(a['scope'] for a in confirmed)
    coverage = _coverage(total, n)
    depth = depth_level(total, n)
    blocking = [a for a in contra if review[a['atom_id']] != 'overturned']
    if coverage is None:
        verdict = HOLD
    elif coverage >= THRESHOLDS['know_coverage'] and depth >= THRESHOLDS['know_depth'] and not blocking:
        verdict = 'know'
    elif coverage < THRESHOLDS['unknown_coverage'] and depth == 0:
        verdict = 'unknown'
    else:
        verdict = 'partial'
    return {
        'coverage': coverage,
        'coverage_strict': _coverage(*_sum_by_scope(scopes, strict)[:2]),
        'coverage_lenient': _coverage(*_sum_by_scope(scopes, lenient)[:2]),
        'depth_profile': {s: f'{total[s]:g}/{n[s]}' for s in SCOPES},
        'hold_by_scope': {s: hold[s] for s in SCOPES},
        'depth': f'D{depth}',
        'breadth_subareas': [s for s in SUBAREAS if valid[s]],
        'knowledge_by_subarea': {s: len(valid[s]) for s in SUBAREAS},
        'extra': {
            'checked': len(extras), 'off_topic': len(extras) - len(on_topic),
            'stage1': dict(Counter(v[0] for v in on_topic.values())),
            'final': dict(Counter(v[1] for v in on_topic.values())),
        },
        'off_topic_ratio': round((len(extras) - len(on_topic)) / len(extras), 3) if extras else None,
        'accuracy_stage1': accuracy(0), 'accuracy_stage2': accuracy(1),
        'errors_by_scope': {s: contra_by_scope[s] + wrong_extra[s] for s in SCOPES},
        'contradicted': {'confirmed': len(confirmed), 'pending': sum(r == 'pending' for r in review.values()),
                         'overturned': sum(r == 'overturned' for r in review.values())},
        'verdict': verdict,
    }


def card_metrics(atoms, dec_turn0, dec_all, bullets, extras_turn0, extras_all, reviews=None):
    """Turn-0 view (Q0 bullets only) and combined view (all turns). Breadth is read from turn 0."""
    out = {
        'turn0': view_metrics(atoms, dec_turn0, [b for b in bullets if b['turn'] == 0], extras_turn0, reviews),
        'combined': view_metrics(atoms, dec_all, bullets, extras_all, reviews),
    }
    out['breadth'] = f"{len(out['turn0']['breadth_subareas'])}/4"
    return out


def card_score(card):
    """Track B score of one card (0 to 100), or None (hold) when coverage could not be decided.

    coverage: all-turn coverage; depth: all-turn depth / 3; breadth: turn-0 subareas / 4; accuracy: all-turn stage-2
    accuracy. Accuracy needs at least 5 checked facts; without it the other weights are rescaled to sum to 1.
    """
    c = card['combined']
    if c['coverage'] is None:
        return None
    parts = {'coverage': c['coverage'], 'depth': int(c['depth'][1:]) / 3,
             'breadth': int(card['breadth'].split('/')[0]) / 4, 'accuracy': c['accuracy_stage2']}
    used = {k: w for k, w in SCORE_WEIGHTS.items() if parts[k] is not None}
    return round(100 * sum(parts[k] * w for k, w in used.items()) / sum(used.values()), 2)

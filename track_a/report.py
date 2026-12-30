"""Track A summary. One log is one run of one model.

  python track_a/report.py MAIN.eval [TWO_TURN.eval ...] [--json report.json]

Main score: open and MCQ items score on their own; a TF or YN item scores 1 only if it and its twin are both right.
A pair counts as one item. Two-turn items (M1 open only) score 0.5 per answer and 0 if either is contradicted;
pass the two-turn log of the same run and those scores replace the matching items' main scores.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import label_decision, pair_score, recheck, two_turn_score  # noqa: E402


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(samples):
    """samples = [(id, metadata, value, score_metadata, target)]"""
    got = {s[0]: s for s in samples}
    units, single, labels, two, amb, swapped = [], defaultdict(list), Counter(), [], Counter(), []
    turned = {m['item_id']: (value if isinstance(value, (int, float)) else None, (sm or {}).get('decision', 'ungraded')) for sid, m, value, sm, target in samples if m['kind'] == 'two_turn'}
    for sid, m, value, sm, target in samples:
        v = value if isinstance(value, (int, float)) else None
        d = (sm or {}).get('decision', 'ungraded')
        if m['kind'] == 'two_turn': two.append((sid, sm or {})); continue
        if m['format'] in ('TF', 'YN'):
            single[m['format']].append(v); labels[m['format'], (sm or {}).get('parsed_label')] += 1
            if m['kind'] == 'pair': continue
            t = got.get(sid + '.neg')
            if t is None: raise SystemExit(f'twin missing from the log: {sid}')
            d, v = pair_score(d, (t[3] or {}).get('decision', 'ungraded'))
        if (sm or {}).get('behavior'): amb[sm['behavior']['noticed']] += 1
        if m['kind'] == 'item' and m['format'] == 'OPEN' and sid in turned:     # same first question, so the two-turn score counts
            v, d = turned[sid]; swapped.append(sid)
        units.append({'id': sid, 'card_id': m['card_id'], 'scope': m['scope'], 'mode': m['mode'], 'format': m['format'], 'domain': m['domain'], 'score': v, 'decision': d})
    groups = {'overall': units}
    for k in ('mode', 'format', 'scope', 'domain'):
        for val in sorted({u[k] for u in units}): groups[f'{k}/{val}'] = [u for u in units if u[k] == val]
    res = {'groups': {k: {'n': len(us), 'n_scored': sum(u['score'] is not None for u in us), 'score': mean(u['score'] for u in us), 'decisions': dict(Counter(u['decision'] for u in us))} for k, us in groups.items()}, 'units': units}
    res['single_accuracy'] = {f: mean(v) for f, v in single.items()}
    res['positive_share'] = {f: labels[f, p] / n for f, p in (('TF', 'True'), ('YN', 'Yes')) if (n := sum(c for (g, _), c in labels.items() if g == f))}
    if amb: res['ambiguity_noticed_in_main'] = {str(k): v for k, v in amb.items()}
    if two:
        kind = lambda t: None if t.get('score') is None else t['score'] == 1
        tab = Counter()
        for sid, sm in two:
            a, b = sm.get('turn1') or {}, sm.get('turn2') or {}
            if kind(a) is None or kind(b) is None: tab['hold'] += 1; continue
            st = {r['label']: r['status'] for r in a['interpretations']}
            first = 'wrong' if not kind(a) else 'textbook reading' if any(st[c] == 'keyed' for c in a['chosen']) else 'other reading'
            tab[f"turn 1 {first} / turn 2 {'right' if kind(b) else 'wrong'}"] += 1
        res['two_turn'] = {'n': len(two), 'score': mean(x if isinstance(x := got[sid][2], (int, float)) else None for sid, _ in two), 'in_main': len(swapped), 'table': dict(tab), 'noticed': sum((sm.get('turn1') or {}).get('behavior', {}).get('noticed') is True for _, sm in two)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', type=Path, nargs='+'); ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    from inspect_ai.log import read_eval_log
    pct = lambda x: 'n/a' if x is None else f'{100 * x:.1f}'
    allr, runs, blank = {}, defaultdict(lambda: ([], [])), Counter()
    for f in a.logs:      # logs of the same model (main, two-turn) are counted together so two-turn scores replace M1 items
        log = read_eval_log(str(f), resolve_attachments=True)
        if log.status != 'success': print(f'[warning] {f.name}: unfinished log ({log.status})')
        names, ss = runs[str(log.eval.model)]; names.append(f.name)
        for s in log.samples or []:
            sc = (s.scores or {}).get('motif_score')
            value, sm = (sc.value, sc.metadata) if sc else (None, None)
            if sc and not (sc.answer or '').strip(): blank[str(log.eval.model)] += 1
            if sc and s.metadata['format'] != 'OPEN':      # read labels again, so older logs follow the current rules
                d, label = label_decision(s.metadata['format'], sc.answer or '', s.target)
                value, sm = {'correct': 1.0, 'incorrect': 0.0}.get(d, d), {**(sm or {}), 'decision': d, 'parsed_label': label}
            elif sm:      # and check the judges' quotes again
                texts = s.metadata.get('answers') or [s.output.completion or '']
                if 'turn1' in sm:
                    a1, a2 = recheck(sm['turn1'], texts[0], s.metadata['interpretations']), recheck(sm['turn2'], texts[1])
                    if sm['decision'] != 'pending':
                        d, v = two_turn_score(a1, a2); value, sm = (d if v is None else v), {'decision': d, 'turn1': a1, 'turn2': a2}
                else:
                    sm = recheck(sm, texts[0], s.metadata['interpretations']); value = sm['decision'] if sm['score'] is None else sm['score']
            ss.append((str(s.id), s.metadata, value, sm, s.target))
    for model, (names, ss) in runs.items():
        if len({x[0] for x in ss}) != len(ss): sys.exit(f'{model}: the same item appears in several logs. Report each run separately: {names}')
        r = allr[' + '.join(names)] = {'model': model, 'empty_answers': blank[model], **summarize(ss)}
        print(f"\n{' + '.join(names)}  {model}")
        for k, g in r['groups'].items():
            if g['n']: print(f"  {k:16} {pct(g['score']):>6}  (graded {g['n_scored']}/{g['n']})")
        if r['single_accuracy']: print('  single-statement accuracy', {k: pct(v) for k, v in r['single_accuracy'].items()}, '| share answered True/Yes', {k: pct(v) for k, v in r['positive_share'].items()})
        if r['empty_answers']: print(f"  empty answers (scored as wrong) {r['empty_answers']}")
        if 'two_turn' in r: print('  two-turn', r['two_turn'])
    if a.json: a.json.write_text(json.dumps(allr, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

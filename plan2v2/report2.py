"""새 버전 결과 집계. 로그 하나가 모델 하나의 한 회차입니다.

  python plan2v2/report2.py LOG.eval [LOG.eval ...] [--json out.json]

본 점수: 서술형과 객관식은 문항 점수, T/F와 Yes/No는 원본과 짝을 모두 맞혀야 1점입니다. 쌍은 1문항으로 셉니다.
두 번 묻는 문항(M1 서술형에만 있음)은 첫 답 0.5점, 두 번째 답 0.5점이고, 하나라도 모순이면 0점입니다. 같은 회차의 두 번 묻기 기록을 함께 주면 본 점수의 그 문항 점수를 이 점수로 바꿉니다.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grading2 import pair_score  # noqa: E402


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
            if t is None: raise SystemExit(f'짝이 로그에 없습니다: {sid}')
            d, v = pair_score(d, (t[3] or {}).get('decision', 'ungraded'))
        if (sm or {}).get('behavior'): amb[sm['behavior']['noticed']] += 1
        if m['kind'] == 'item' and m['format'] == 'OPEN' and sid in turned:     # 첫 질문이 이 문항과 같으므로 두 번 묻기 점수로 셉니다.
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
            if kind(a) is None or kind(b) is None: tab['보류'] += 1; continue
            st = {r['label']: r['status'] for r in a['interpretations']}
            first = '오답' if not kind(a) else '교재 해석' if any(st[c] == 'keyed' for c in a['chosen']) else '다른 해석'
            tab[f"1번째 {first} / 2번째 {'정답' if kind(b) else '오답'}"] += 1
        res['two_turn'] = {'n': len(two), 'score': mean(x if isinstance(x := got[sid][2], (int, float)) else None for sid, _ in two), 'in_main': len(swapped), 'table': dict(tab), 'noticed': sum((sm.get('turn1') or {}).get('behavior', {}).get('noticed') is True for _, sm in two)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', type=Path, nargs='+'); ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    from inspect_ai.log import read_eval_log
    pct = lambda x: '없음' if x is None else f'{100 * x:.1f}'
    allr, runs = {}, defaultdict(lambda: ([], []))
    for f in a.logs:      # 같은 모델의 로그(본 문항, 두 번 묻기)는 묶어서 셉니다. 그래야 M1 서술형이 두 번 묻기 점수로 바뀝니다.
        log = read_eval_log(str(f), resolve_attachments=True)
        if log.status != 'success': print(f'[주의] {f.name}: 끝나지 않은 로그 ({log.status})')
        names, ss = runs[str(log.eval.model)]; names.append(f.name)
        for s in log.samples or []:
            sc = (s.scores or {}).get('motif_score')
            ss.append((str(s.id), s.metadata, sc.value if sc else None, sc.metadata if sc else None, s.target))
    for model, (names, ss) in runs.items():
        if len({x[0] for x in ss}) != len(ss): sys.exit(f'{model}: 같은 문항이 여러 로그에 있습니다. 회차마다 따로 실행하세요: {names}')
        r = allr[' + '.join(names)] = {'model': model, **summarize(ss)}
        print(f"\n{' + '.join(names)}  {model}")
        for k, g in r['groups'].items():
            if g['n']: print(f"  {k:16} {pct(g['score']):>6}  (채점 {g['n_scored']}/{g['n']})")
        if r['single_accuracy']: print('  문항 하나씩 본 정답률', {k: pct(v) for k, v in r['single_accuracy'].items()}, '| True, Yes로 답한 비율', {k: pct(v) for k, v in r['positive_share'].items()})
        if 'two_turn' in r: print('  두 번 묻기', r['two_turn'])
    if a.json: a.json.write_text(json.dumps(allr, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

"""검수 결과(result.zip)와 검토 파일로 새 평가 세트를 만듭니다. 모델은 쓰지 않습니다.

  python plan2v2/build_set.py result.zip --review review_a.json --review review_b.json -o data/set_v2.jsonl
  python plan2v2/build_set.py result.zip ... --pilot -o data/pilot_v2.jsonl      # 시험 실행용

검토에서 '수정 필요'로 남은 문항이나 쓸 수 있는 짝이 없는 문항이 있으면 목록을 보여 주고 멈춥니다.
--skip-unready를 붙이면 그 문항을 빼고 만듭니다.
"""
import argparse
import hashlib
import json
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

FLIP = {'True': 'False', 'False': 'True', 'Yes': 'No', 'No': 'Yes'}


def rows(z, name):
    return [json.loads(l) for l in z.read(name).decode('utf-8').split('\n') if l.strip()]


def twin_question(original, text):
    return f'True or False?\n"{text}"' if original.startswith('True or False?') else original.rsplit('\n', 1)[0] + '\n' + text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('result', type=Path); ap.add_argument('--review', type=Path, action='append', default=[])
    ap.add_argument('-o', '--output', type=Path, required=True)
    ap.add_argument('--pilot', action='store_true'); ap.add_argument('--skip-unready', action='store_true')
    a = ap.parse_args()
    with zipfile.ZipFile(a.result) as z:
        items, pairs = rows(z, 'items_revised.jsonl'), {p['item_id']: p for p in rows(z, 'pairs.jsonl')}
    review = {}
    owner = {}
    for d in sorted((json.loads(f.read_text(encoding='utf-8')) for f in a.review), key=lambda d: d.get('saved_at', '')):
        for k, v in d['decisions'].items():     # 같은 사람이 다시 고른 것은 나중에 저장한 쪽을 씁니다.
            if k in review and owner[k] != d['who'] and review[k]['verdict'] != v['verdict']: sys.exit(f"{owner[k]}, {d['who']} 님의 검토 결과가 다릅니다: {k}")
            review[k], owner[k] = v, d['who']
    out, stuck = [], {}
    for o in items:
        i, r = o['item_id'], review.get('item:' + o['item_id'], {})
        if r.get('verdict') == 'fix': stuck[i] = '문항 수정 필요: ' + r.get('note', ''); continue
        if r.get('verdict') == 'original' and o.get('original'):
            o = {**{k: v for k, v in o.items() if k not in ('class', 'first_turn', 'interpretations', 'second_turn', 'second_turn_key_points', 'changed_in')}, **o['original'], 'accept': []}
        meta = {k: o[k] for k in ('card_id', 'concept', 'domain', 'scope', 'mode', 'format', 'key_points', 'accept', 'atom_statement')}
        g = o.get('original') or o      # 바뀐 문항은 12월 답을 다시 쓰지 않습니다. 정답, 선택지, Atom이 바뀐 것도 바뀐 문항입니다.
        meta['changed'] = any(o.get(k) != g.get(k) for k in ('question', 'key_points', 'answer', 'options', 'atom_statement')) or bool(o['accept'])
        amb = o.get('class') == 'A'
        mine = [{'kind': 'item', 'id': i, 'item_id': i, 'question': o['question'], 'answer': o['answer'] or '', **meta, 'interpretations': o['interpretations'] if amb and o['format'] == 'OPEN' else []}]
        if o['format'] in ('TF', 'YN'):
            p, v = pairs.get(i), review.get('pair:' + i, {})
            ok = bool(p) and (v.get('verdict') in ('ok', 'edit') or (p['status'] == 'pass' and not v))
            if p and (p['original_question'] != o['question'] or p['original_answer'] != o['answer']): stuck[i] = '원본이 바뀌어 짝을 다시 만들어야 함'; continue
            if not ok: stuck[i] = '쓸 수 있는 짝이 없음' + (': ' + v['note'] if v.get('note') else ''); continue
            q = twin_question(o['question'], v['text'].strip()) if v.get('verdict') == 'edit' else p['question']
            if q == o['question']: stuck[i] = '짝이 원본과 같음'; continue
            mine.append({'kind': 'pair', 'id': i + '.neg', 'item_id': i, 'question': q, 'answer': FLIP[o['answer']], **meta, 'interpretations': []})
        if amb and o['format'] == 'OPEN':      # 두 번 묻기는 M1 서술형에만 둡니다. 다른 형식의 모호한 문항은 본 문항을 고쳐 해석을 하나로 정했습니다.
            # 2번째 답 채점에도 지금 Atom(검수에서 고친 것)을 씁니다. 1안 카드와 같습니다.
            mine.append({'kind': 'two_turn', 'id': i + '.2turn', 'item_id': i, 'question': o['question'], 'answer': '', **meta,
                         'format': 'OPEN', 'mode': 'M1', 'accept': o['accept'], 'interpretations': o['interpretations'], 'next_turns': [o['second_turn']], 'second_key_points': o['second_turn_key_points']})
        out += mine
    if stuck:
        print(f'아직 쓸 수 없는 문항 {len(stuck)}개'); [print(f'- {i}: {w}') for i, w in stuck.items()]
        if not a.skip_unready: sys.exit('\n위 문항을 해결한 뒤 다시 실행하세요. 빼고 만들려면 --skip-unready를 붙이세요.')
    if a.pilot:
        rng = random.Random(42); keep = set()
        for f in ('TF', 'YN'): keep |= set(rng.sample(sorted(r['item_id'] for r in out if r['kind'] == 'pair' and r['format'] == f), min(10, sum(r['kind'] == 'pair' and r['format'] == f for r in out))))
        out = [r for r in out if r['kind'] == 'two_turn' or r['item_id'] in keep or (r['kind'] == 'item' and r['format'] == 'OPEN' and r['changed'])]
    if len({r['id'] for r in out}) != len(out): sys.exit('id가 겹칩니다')
    raw = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out).encode('utf-8')
    a.output.write_bytes(raw)
    info = {'sha256': hashlib.sha256(raw).hexdigest(), 'pilot': a.pilot, 'counts': dict(Counter(f"{r['kind']}/{r['format']}" for r in out)),
            'left_out': stuck, 'result_sha256': hashlib.sha256(a.result.read_bytes()).hexdigest(), 'reviews': [f.name for f in a.review]}
    a.output.with_suffix('.manifest.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    print(a.output, info['counts'])


if __name__ == '__main__':
    main()

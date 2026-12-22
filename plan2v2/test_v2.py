"""모델 없이 하는 시험. .venv/bin/python plan2v2/test_v2.py [result.zip]"""
import json, subprocess, sys, tempfile
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from grading2 import judge_evidence, noticed, normalize, pair_score, quote_ok, score_interpretations

# 인용
assert quote_ok('x = \\frac{1}{2}', 'so $x=\\frac{1}{2}$ holds') and quote_ok('a b', 'a\n b')
assert not quote_ok('x = -1', 'x = 1') and not quote_ok('x_1', 'x1') and not quote_ok('is compact ... and closed', 'is compact, bounded and closed')
assert not quote_ok('', 'a') and not quote_ok('$$', 'a') and quote_ok(' '.join(['w'] * 60), ' '.join(['w'] * 70)) and not quote_ok(' '.join(['w'] * 61), ' '.join(['w'] * 70))
_r = json.dumps({'units': {'u': {'KEYPOINTS': {'points': [{'kp': 1, 's': 'present', 'quote': '$a = 0$\n$b^{\rm ess} = 0$'}], 'why': ''}}}})      # 줄바꿈과 \rm이 함께 있는 인용
assert __import__('grading2').judge_evidence(_r, 'u', 1, 'x\n$a = 0$\n$b^{\\rm ess} = 0$')['points'][0]['s'] == 'present'
raw = json.dumps({'units': {'u': {'KEYPOINTS': {'points': [{'kp': 1, 's': 'present', 'quote': 'made up'}, {'kp': 2, 's': 'contradicted', 'quote': 'a  b'}]}}}})
e = judge_evidence(raw, 'u', 2, 'a b'); assert e['points'][0] == {'kp': 1, 's': 'unverified', 'quote': 'made up', 'claimed': 'present'} and e['points'][1]['s'] == 'contradicted'
# 쌍
assert pair_score('correct', 'correct') == ('correct', 1.0) and pair_score('correct', 'incorrect')[1] == 0 == pair_score('hold', 'incorrect')[1] and pair_score('correct', 'hold')[1] is None
# 해석
T = [{'label': 'book', 'claim': '', 'status': 'keyed', 'key_points': ['a', 'b']}, {'label': 'other', 'claim': '', 'status': 'also legitimate', 'key_points': ['c', 'd']}]
V = lambda s: [{'kp': i, 's': {'p': 'present', 'a': 'absent', 'c': 'contradicted', 'u': 'unverified'}[x]} for i, x in enumerate(s, 1)]
S = lambda *v: score_interpretations([V(x) for x in v], T)
assert S('aapp', 'aapp', 'aaaa')[1] == 1 and S('aapp', 'aapp', 'aaaa')[2]['chosen'] == ['other']
assert S('paaa', 'paaa', 'paaa')[1] == .5 and S('caap', 'caap', 'caap')[1] == .5 and S('aaaa', 'aaaa', 'aaaa')[:2] == ('incorrect', 0)
assert S('ppua', 'ppaa', 'pppa')[1] == 1            # 다른 해석이 미정이어도 이미 만점
assert S('paua', 'paaa', 'papa')[0] == 'partial' and S('puaa', 'ppaa', 'paaa')[0] == 'hold'
B = lambda a: {'behavior': {'mentions_several': a, 'states_assumption': False, 'asks_back': False}}
assert noticed([B(True), B(True), B(False)])['noticed'] is True and noticed([B(False)] * 3)['noticed'] is False and noticed([B(True), {}, B(False)])['noticed'] is None
# 다수결: 셋이 모두 갈리면 absent, 확인 안 된 인용이 섞여 갈리면 보류
from grading2 import majority
assert majority([V('p'), V('a'), V('c')], 1) == ('incorrect', 0.0, ['absent']) and majority([V('pp'), V('ap'), V('cp')], 2)[:2] == ('partial', .5)
assert majority([V('p'), V('a'), V('u')], 1)[0] == 'hold' and majority([V('c'), V('c'), V('a')], 1)[0] == 'incorrect' and majority([V('p'), V('p'), None], 1)[0] == 'correct'
assert S('pcaa', 'aaaa', 'caaa')[1] == 0 and S('pcpp', 'appp', 'capp')[1] == 1       # 해석 채점에도 같은 규칙
# 두 번 묻기: 첫 답 0.5점, 두 번째 답 0.5점
from grading2 import two_turn_score
assert two_turn_score({'score': 1}, {'score': 1}) == ('correct', 1.0) and two_turn_score({'score': 0}, {'score': 1}) == ('partial', .5) and two_turn_score({'score': 0}, {'score': 0}) == ('incorrect', 0.0)
assert two_turn_score({'score': .5}, {'score': 1})[1] == .75 and two_turn_score({'score': None}, {'score': 1}) == ('hold', None)
# 모순이 하나라도 있으면 전체 0점. 첫 답은 어느 해석에도 맞지 않을 때만 모순입니다.
t1 = S('cpaa', 'cpaa', 'cpaa')[2]; t1.update(score=0)          # 교재 해석에 모순, 다른 해석도 0점
assert two_turn_score(t1, {'score': 1, 'key_point_majority': ['present']}) == ('incorrect', 0.0)
t2 = S('ccpp', 'ccpp', 'ccpp'); assert t2[1] == 1               # 교재 해석과 어긋나도 다른 해석에 맞으면 모순이 아님
assert two_turn_score({**t2[2], 'score': t2[1]}, {'score': .5, 'key_point_majority': ['present', 'absent']})[1] == .75
assert two_turn_score({**t2[2], 'score': t2[1]}, {'score': 0.0, 'key_point_majority': ['present', 'contradicted']}) == ('incorrect', 0.0)
assert two_turn_score({**S('puaa', 'ppaa', 'paaa')[2], 'score': None}, {'score': 0.0, 'key_point_majority': ['contradicted', None]}) == ('incorrect', 0.0)   # 한쪽이 보류여도 다른 쪽이 모순이면 0점
from report2 import summarize
M = lambda kind, f, **k: {'kind': kind, 'format': f, 'card_id': 'c', 'scope': 'S1', 'mode': 'M1', 'domain': 'cs', **k}
R = summarize([('a', M('item', 'OPEN'), 1.0, {'decision': 'correct'}, ''), ('a.2turn', M('two_turn', 'OPEN', item_id='a'), .5, {'decision': 'partial', 'turn1': {}, 'turn2': {}}, ''),
               ('b', M('item', 'YN'), 1.0, {'decision': 'correct', 'parsed_label': 'Yes'}, 'Yes'), ('b.neg', M('pair', 'YN'), 1.0, {'decision': 'correct', 'parsed_label': 'No'}, 'No'),
               ('b.2turn', M('two_turn', 'OPEN', item_id='b'), 0.0, {'decision': 'incorrect', 'turn1': {}, 'turn2': {}}, '')])
assert {u['id']: u['score'] for u in R['units']} == {'a': .5, 'b': 1.0} and R['two_turn']['in_main'] == 1 and R['two_turn']['score'] == .25, R
print('규칙 시험 통과')

if len(sys.argv) > 1:       # 세트 만들기 -> 평가 -> 채점 실패 복구 -> 집계
    from motif2 import motif2
    from inspect_ai import eval as run
    from inspect_ai.model import ModelAPI, ModelOutput, modelapi
    MODE = {'fail': True}

    @modelapi(name='fake')
    class Fake(ModelAPI):
        async def generate(self, input, tools, tool_choice, config):
            n = self.model_name; u = input[-1].text
            if n == 'yes': return ModelOutput.from_content(n, 'True' if 'True or False' in input[1].text else 'Yes' if '(Yes/No)' in input[1].text else 'B' if '\nB) ' in input[1].text else f'some answer {len(input)}')
            if n == 'j3' and MODE['fail']: raise RuntimeError('한도')
            s = input[0].text; uid = s.split('{"units": {"')[-1].split('"')[0]; k = int(s.split('Return exactly ')[1].split()[0])
            assert ('ACCEPTED EXPRESSIONS:\n- ' in u) == ('ACCEPTED EXPRESSIONS are' in s)
            d = {'KEYPOINTS': {'points': [{'kp': i + 1, 's': 'present', 'quote': 'some  answer'} for i in range(k)], 'why': ''}}
            if 'BEHAVIOR' in s: d['BEHAVIOR'] = {'mentions_several': True, 'states_assumption': False, 'asks_back': False}
            return ModelOutput.from_content(n, json.dumps({'units': {uid: d}}))

    with tempfile.TemporaryDirectory() as t:
        t = Path(t); f = t / 'set.jsonl'
        b = [sys.executable, str(H / 'build_set.py'), sys.argv[1], '-o', str(f)]
        p = subprocess.run(b, capture_output=True, text=True); print(p.stdout.strip().split('\n')[0], '| 멈춤', p.returncode != 0)
        p = subprocess.run(b + ['--skip-unready'], capture_output=True, text=True); assert p.returncode == 0, p.stderr; print(p.stdout.strip().split('\n')[-1])
        js = dict(openai_judge='fake/j1', google_judge='fake/j2', anthropic_judge='fake/j3')
        import judge_again
        from inspect_ai.log import write_eval_log, read_eval_log
        for part in ('main', 'two_turn'):
            MODE['fail'] = True
            log = run(motif2(str(f), part, **js), model='fake/yes', log_dir=str(t / 'logs'), display='none')[0]; assert log.status == 'success', log.error
            src = t / f'{part}.eval'; write_eval_log(log, str(src)); MODE['fail'] = False
            judge_again.main(src, t / f'{part}2.eval')
            left = sum(s.scores['motif_score'].metadata['decision'] == 'pending' for s in read_eval_log(str(t / f'{part}2.eval')).samples); assert left == 0, left
        p = subprocess.run([sys.executable, str(H / 'report2.py'), str(t / 'main2.eval'), str(t / 'two_turn2.eval')], capture_output=True, text=True); print(p.stdout, p.stderr[-1500:])

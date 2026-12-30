"""Track A tests without real models.

  python -I tests/test_track_a.py          # scoring rules
  python -I tests/test_track_a.py --e2e    # also a fake-model run on data/track_a.jsonl: eval, rejudge, report
"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; H = ROOT / 'track_a'; sys.path[:0] = [str(H), str(ROOT / 'common')]
from scoring import judge_evidence, noticed, normalize, pair_score, quote_ok, score_interpretations

# quotes
assert quote_ok('x = \\frac{1}{2}', 'so $x=\\frac{1}{2}$ holds') and quote_ok('a b', 'a\n b')
assert not quote_ok('x = -1', 'x = 1') and not quote_ok('x_1', 'x1') and quote_ok('is compact ... and closed', 'is compact, bounded and closed')
assert not quote_ok('', 'a') and not quote_ok('$$', 'a') and quote_ok(' '.join(['w'] * 60), ' '.join(['w'] * 70)) and not quote_ok(' '.join(['w'] * 61), ' '.join(['w'] * 70))
_a = 'A set is closed under finite unions, contains \\(\\psi(\\bar a)\\), and a “trap” graph is built from it.'
assert all(quote_ok(q, _a) for q in ('A set is closed ... contains', 'closed under finite [...] graph is built from it', 'A set is closed under graph is built from it', 'finite unions, contains ψ(ā), and a trap graph'))      # shortened, or the same symbols written differently
assert not any(quote_ok(q, _a) for q in ('A set is closed ... never empty', 'A set is open under finite unions', 'closed ...', 'The family is stable under unions'))      # not in the answer, or too little of it
_t = {'decision': 'hold', 'score': None, 'judges': [{'points': [{'kp': 1, 's': 'absent', 'quote': ''}]}, {'points': [{'kp': 1, 's': 'present', 'quote': 'A set'}]}, {'points': [{'kp': 1, 's': 'unverified', 'claimed': 'present', 'quote': 'A set is closed ... contains'}]}]}
from scoring import recheck  # noqa: E402
assert (recheck(_t, _a)['decision'], recheck(_t, _a)['score']) == ('correct', 1.0) and recheck(_t, 'Something else.') is _t and _t['judges'][2]['points'][0]['s'] == 'unverified'
_r = json.dumps({'units': {'u': {'KEYPOINTS': {'points': [{'kp': 1, 's': 'present', 'quote': '$a = 0$\n$b^{\rm ess} = 0$'}], 'why': ''}}}})      # quote with a line break and \rm
assert __import__('scoring').judge_evidence(_r, 'u', 1, 'x\n$a = 0$\n$b^{\\rm ess} = 0$')['points'][0]['s'] == 'present'
raw = json.dumps({'units': {'u': {'KEYPOINTS': {'points': [{'kp': 1, 's': 'present', 'quote': 'made up'}, {'kp': 2, 's': 'contradicted', 'quote': 'a  b'}]}}}})
e = judge_evidence(raw, 'u', 2, 'a b'); assert e['points'][0] == {'kp': 1, 's': 'unverified', 'quote': 'made up', 'claimed': 'present'} and e['points'][1]['s'] == 'contradicted'
# pairs
from scoring import label_decision  # noqa: E402
assert label_decision('YN', ' \n', 'Yes') == ('incorrect', None) and label_decision('YN', 'It depends.', 'Yes') == ('hold', None) and label_decision('TF', 'False.', 'False') == ('correct', 'False')      # no answer is wrong, an unreadable one is a hold
assert [label_decision('MCQ', t, 'B')[0] for t in ('**B**\n\nIf w is in I, option A fails.', 'B', '(B)', 'B. text', 'The answer is B.')] == ['correct'] * 5
assert [label_decision('MCQ', t, 'A')[0] for t in ('A graph is a set.', 'None of them.', 'Option A or option B')] == ['hold', 'incorrect', 'hold']
assert pair_score('correct', 'correct') == ('correct', 1.0) and pair_score('correct', 'incorrect')[1] == 0 == pair_score('hold', 'incorrect')[1] and pair_score('correct', 'hold')[1] is None
# interpretations
T = [{'label': 'book', 'claim': '', 'status': 'keyed', 'key_points': ['a', 'b']}, {'label': 'other', 'claim': '', 'status': 'also legitimate', 'key_points': ['c', 'd']}]
V = lambda s: [{'kp': i, 's': {'p': 'present', 'a': 'absent', 'c': 'contradicted', 'u': 'unverified'}[x]} for i, x in enumerate(s, 1)]
S = lambda *v: score_interpretations([V(x) for x in v], T)
assert S('aapp', 'aapp', 'aaaa')[1] == 1 and S('aapp', 'aapp', 'aaaa')[2]['chosen'] == ['other']
assert S('paaa', 'paaa', 'paaa')[1] == .5 and S('caap', 'caap', 'caap')[1] == .5 and S('aaaa', 'aaaa', 'aaaa')[:2] == ('incorrect', 0)
assert S('ppua', 'ppaa', 'pppa')[1] == 1            # already full marks even with another interpretation undecided
assert S('paua', 'paaa', 'papa')[0] == 'partial' and S('puaa', 'ppaa', 'paaa')[0] == 'hold'
B = lambda a: {'behavior': {'mentions_several': a, 'states_assumption': False, 'asks_back': False}}
assert noticed([B(True), B(True), B(False)])['noticed'] is True and noticed([B(False)] * 3)['noticed'] is False and noticed([B(True), {}, B(False)])['noticed'] is None
# majority: a three-way split is absent; a split with an unverified quote is a hold
from scoring import majority
assert majority([V('p'), V('a'), V('c')], 1) == ('incorrect', 0.0, ['absent']) and majority([V('pp'), V('ap'), V('cp')], 2)[:2] == ('partial', .5)
assert majority([V('p'), V('a'), V('u')], 1)[0] == 'hold' and majority([V('c'), V('c'), V('a')], 1)[0] == 'incorrect' and majority([V('p'), V('p'), None], 1)[0] == 'correct'
assert S('pcaa', 'aaaa', 'caaa')[1] == 0 and S('pcpp', 'appp', 'capp')[1] == 1       # same rule for interpretation scoring
# two-turn: 0.5 per answer
from scoring import two_turn_score
assert two_turn_score({'score': 1}, {'score': 1}) == ('correct', 1.0) and two_turn_score({'score': 0}, {'score': 1}) == ('partial', .5) and two_turn_score({'score': 0}, {'score': 0}) == ('incorrect', 0.0)
assert two_turn_score({'score': .5}, {'score': 1})[1] == .75 and two_turn_score({'score': None}, {'score': 1}) == ('hold', None)
# any contradiction gives 0; a first answer is contradicted only if it fits no interpretation
t1 = S('cpaa', 'cpaa', 'cpaa')[2]; t1.update(score=0)          # contradicts the textbook reading and fits no other
assert two_turn_score(t1, {'score': 1, 'key_point_majority': ['present']}) == ('incorrect', 0.0)
t2 = S('ccpp', 'ccpp', 'ccpp'); assert t2[1] == 1               # fits another interpretation, so not a contradiction
assert two_turn_score({**t2[2], 'score': t2[1]}, {'score': .5, 'key_point_majority': ['present', 'absent']})[1] == .75
assert two_turn_score({**t2[2], 'score': t2[1]}, {'score': 0.0, 'key_point_majority': ['present', 'contradicted']}) == ('incorrect', 0.0)
assert two_turn_score({**S('puaa', 'ppaa', 'paaa')[2], 'score': None}, {'score': 0.0, 'key_point_majority': ['contradicted', None]}) == ('incorrect', 0.0)   # one side on hold, the other contradicted: 0
from report import summarize
M = lambda kind, f, **k: {'kind': kind, 'format': f, 'card_id': 'c', 'scope': 'S1', 'mode': 'M1', 'domain': 'cs', **k}
R = summarize([('a', M('item', 'OPEN'), 1.0, {'decision': 'correct'}, ''), ('a.2turn', M('two_turn', 'OPEN', item_id='a'), .5, {'decision': 'partial', 'turn1': {}, 'turn2': {}}, ''),
               ('b', M('item', 'YN'), 1.0, {'decision': 'correct', 'parsed_label': 'Yes'}, 'Yes'), ('b.neg', M('pair', 'YN'), 1.0, {'decision': 'correct', 'parsed_label': 'No'}, 'No'),
               ('b.2turn', M('two_turn', 'OPEN', item_id='b'), 0.0, {'decision': 'incorrect', 'turn1': {}, 'turn2': {}}, '')])
assert {u['id']: u['score'] for u in R['units']} == {'a': .5, 'b': 1.0} and R['two_turn']['in_main'] == 1 and R['two_turn']['score'] == .25, R
print('scoring rules: ok')

# a two-turn item reaches a CLI model as one conversation: the second call resumes the first one's session and carries only the new question
import asyncio, os
import providers
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
SENT = []


async def fake_run(args, stdin, cwd):
    SENT.append((args, stdin, cwd)); assert os.path.isdir(cwd)
    if args[0] == 'claude': return json.dumps({'result': f'answer {len(SENT)}', 'stop_reason': 'end_turn', 'modelUsage': {'m': {}}})
    Path(args[args.index('-o') + 1]).write_text(f'answer {len(SENT)}', encoding='utf-8')
    return json.dumps({'type': 'thread.started', 'thread_id': 'thread-1'})


async def two_turns(api):
    chat = [ChatMessageSystem(content='sys'), ChatMessageUser(content='Q1')]
    with providers.keep_session(): first = (await api.generate(chat, [], 'none', None)).completion
    chat += [ChatMessageAssistant(content=first), ChatMessageUser(content='Q2')]
    second = (await api.generate(chat, [], 'none', None)).completion
    try: await api.generate(chat, [], 'none', None)            # that session is used up: an error, never a flattened prompt
    except RuntimeError as error: assert 'first turn' in str(error)
    else: raise AssertionError('a conversation without a saved session was sent')
    await api.generate(chat[:2], [], 'none', None)             # a single question saves no session
    return first, second

_run, providers._run = providers._run, fake_run
for cls in (providers.ClaudeCLI, providers.CodexCLI):
    SENT.clear(); assert asyncio.run(two_turns(cls('m'))) == ('answer 1', 'answer 2')
    (a1, in1, d1), (a2, in2, d2), (a3, in3, d3) = SENT
    assert (in1, in2, in3) == ('Q1', 'Q2', 'Q1') and d1 == d2 != d3 and not os.path.exists(d1) and not os.path.exists(d3), SENT
    if cls is providers.ClaudeCLI: assert a1[a1.index('--session-id') + 1] == a2[a2.index('--resume') + 1] and '--no-session-persistence' in a3 and '--no-session-persistence' not in a1 + a2
    else: assert a2[-3:] == ['resume', 'thread-1', '-'] and 'resume' not in a1 + a3 and '--ephemeral' in a3 and '--ephemeral' not in a1 + a2
providers._run = _run
print('CLI two-turn sessions: ok')


if '--e2e' in sys.argv:       # eval -> rejudge failed judge calls -> report, on the real set file with a fake model
    from task import track_a
    from inspect_ai import eval as run
    from inspect_ai.model import ModelAPI, ModelOutput, modelapi
    from inspect_ai.log import write_eval_log, read_eval_log
    import rejudge
    MODE = {'fail': True}

    @modelapi(name='fake')
    class Fake(ModelAPI):
        async def generate(self, input, tools, tool_choice, config):
            n = self.model_name; u = input[-1].text
            if n == 'yes': return ModelOutput.from_content(n, 'True' if 'True or False' in input[1].text else 'Yes' if '(Yes/No)' in input[1].text else 'B' if '\nB) ' in input[1].text else f'some answer {len(input)}')
            if n == 'j3' and MODE['fail']: raise RuntimeError('quota')
            s = input[0].text; uid = s.split('{"units": {"')[-1].split('"')[0]; k = int(s.split('Return exactly ')[1].split()[0])
            assert ('ACCEPTED EXPRESSIONS:\n- ' in u) == ('ACCEPTED EXPRESSIONS are' in s)
            d = {'KEYPOINTS': {'points': [{'kp': i + 1, 's': 'present', 'quote': 'some  answer'} for i in range(k)], 'why': ''}}
            if 'BEHAVIOR' in s: d['BEHAVIOR'] = {'mentions_several': True, 'states_assumption': False, 'asks_back': False}
            return ModelOutput.from_content(n, json.dumps({'units': {uid: d}}))

    js = dict(openai_judge='fake/j1', google_judge='fake/j2', anthropic_judge='fake/j3')
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for part, limit in (('main', 60), ('two_turn', 4)):
            MODE['fail'] = True
            log = run(track_a(str(ROOT / 'data' / 'track_a.jsonl'), part, **js), model='fake/yes', limit=limit, log_dir=str(t / 'logs'), display='none')[0]
            assert log.status == 'success', log.error
            src = t / f'{part}.eval'; write_eval_log(log, str(src)); MODE['fail'] = False
            rejudge.main(src, t / f'{part}2.eval')
            left = sum(s.scores['motif_score'].metadata['decision'] == 'pending' for s in read_eval_log(str(t / f'{part}2.eval')).samples); assert left == 0, left
        p = subprocess.run([sys.executable, '-I', str(H / 'report.py'), str(t / 'main2.eval'), str(t / 'two_turn2.eval')], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-1500:]
        print(p.stdout)
    print('end-to-end: ok')

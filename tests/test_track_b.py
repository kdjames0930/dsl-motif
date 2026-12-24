"""Track B re-judging test with fake models: which judges are called, reused, and recorded.

  python -I tests/test_track_b.py
"""
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'track_b'))
import rejudge  # noqa: E402
from inspect_ai import eval as run  # noqa: E402
from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402
from inspect_ai.model import ModelAPI, ModelOutput, modelapi  # noqa: E402
from report import export, rows  # noqa: E402
from task import JUDGES, track_b  # noqa: E402

CALLS, DOWN = Counter(), set()


@modelapi(name='fake')
class Fake(ModelAPI):
    async def generate(self, input, tools, tool_choice, config):
        name, system, user = self.model_name, input[0].text, input[-1].text
        if name == 'answers':
            return ModelOutput.from_content(name, '- Alpha states the definition.\n- Beta gives an unrelated remark.')
        CALLS[name] += 1
        if name in DOWN and 'Card two' in user:
            raise ValueError('quota')
        uid = re.search(r'"units": \{"([0-9a-f-]{36})"', system)[1]
        if '"atoms": [' in system:
            unit = {'atoms': [{'a': 1, 's': 'present', 'quotes': ['Alpha states the definition.']}], 'why': ''}
        elif '"bullets": [' in system:
            unit = {'bullets': [{'b': b, 'fact': True, 'atom': 1 if 'Alpha' in text else None, 'subarea': 'components',
                                 'scope': 'S1'} for b, text in re.findall(r'\[(t\d-b\d+)\] (.*)', user)]}
        else:
            n = len(re.findall(r'^\d+\. ', user.split('CLAIMS:')[1], re.M))
            unit = {'claims': [{'c': i + 1, 'off_topic': False, 'source': 'not_in_source', 'evidence': [],
                                'own': 'correct'} for i in range(n)], 'why': ''}
        return ModelOutput.from_content(name, json.dumps({'units': {uid: unit}}))


def rejudged(src, dst, *options):
    CALLS.clear()
    sys.argv = ['rejudge.py', str(src), str(dst), '--cards', str(dst.parent / 'cards.jsonl'), *options]
    rejudge.main()
    log = read_eval_log(str(dst), resolve_attachments=True)
    metas = [s.scores['track_b_score'].metadata for s in log.samples]
    assert all(m['complete'] for m in metas)
    report = export(log, list(rows(log, None)), None, None)
    return dict(CALLS), report['settings']['judges'], {n for m in metas for n in rejudge.voters(m['judges'])}


def card(card_id, concept):
    return {'card_id': card_id, 'concept': concept, 'domain': 'cs', 'source_code': 'CS-X', 'field': 'testing',
            'atoms': [{'atom_id': card_id + '-1', 'scope': 'S1', 'item_id': card_id, 'statement': 'Alpha.'}],
            'source_sentences': [{'id': 's1', 'text': 'Alpha.'}]}


assert JUDGES[1].endswith('gemini-3.8-flash')
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    (t / 'cards.jsonl').write_text('\n'.join(json.dumps(card(*c)) for c in (('C1', 'Card one'), ('C2', 'Card two'))))
    DOWN.add('claude')
    log = run(track_b(cards=str(t / 'cards.jsonl'), openai_judge='fake/gpt', google_judge='fake/gemini-old',
                      anthropic_judge='fake/claude', embedding_model='fake'),
              model='fake/answers', log_dir=str(t / 'logs'), display='none')[0]
    assert log.status == 'success', log.error
    write_eval_log(log, str(t / 'in.eval'))
    DOWN.clear()
    # retry of a failed card: the log's own judges, and only the calls that failed (labels, two views, extra claims)
    calls, panel, votes = rejudged(t / 'in.eval', t / 'retry.eval', '--pending-only')
    assert panel == ['fake/gpt', 'fake/gemini-old', 'fake/claude'] and votes == {'gpt', 'gemini-old', 'claude'}
    assert calls == {'claude': 4}, calls
    # a new Gemini judge: both cards, only its calls, and no vote of the old one is left
    calls, panel, votes = rejudged(t / 'retry.eval', t / 'moved.eval', '--pending-only', '--google-judge', 'fake/gemini-new')
    assert panel == ['fake/gpt', 'fake/gemini-new', 'fake/claude'] and votes == {'gpt', 'gemini-new', 'claude'}
    assert calls == {'gemini-new': 8}, calls
    # nothing left to do
    assert rejudged(t / 'moved.eval', t / 'again.eval', '--pending-only')[0] == {}
    # an old log: score under its former name, evaluated model on a provider that is not set up, one atom rewritten since
    log = read_eval_log(str(t / 'moved.eval'), resolve_attachments=True)
    log.eval.model = 'openai-api/gone/model'
    for s in log.samples:
        s.scores = {'plan1_score': s.scores['track_b_score']}
    write_eval_log(log, str(t / 'old.eval'))
    new = card('C1', 'Card one')
    new['atoms'][0]['statement'] = 'Alpha, rewritten.'
    (t / 'cards.jsonl').write_text('\n'.join(map(json.dumps, (new, card('C2', 'Card two')))))
    calls, _, votes = rejudged(t / 'old.eval', t / 'updated.eval', '--pending-only')
    assert calls == {'gpt': 3, 'gemini-new': 3, 'claude': 3}, calls      # C1 only: labels and two views; extra claims reused
    atoms = {s.id: s.metadata['atoms'][0]['statement'] for s in read_eval_log(str(t / 'updated.eval')).samples}
    assert atoms == {'C1': 'Alpha, rewritten.', 'C2': 'Alpha.'}
print('Track B re-judging: ok')
